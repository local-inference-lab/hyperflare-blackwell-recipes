# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Amazon-FMR/Ergo-dspark accepted-context writer and causal sliding-window Qwen3 drafter."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch

from hyperflare_recipes.components.collectives import PreparedChunkedAllReduce
from hyperflare_recipes.components.dspark import _prepare_context_gather
from hyperflare_recipes.components.embedding import PreparedEmbedding, PreparedShardedEmbedding
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.speculation import SpeculativeRngState
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .pool import DRAFT_KV_DTYPE, PAGE_TOKENS


def inverse_frequencies(draft, device) -> torch.Tensor:
    """Compute Qwen3 FP32 rotary inverse frequencies for the draft layers."""
    inv = persistent_copy(
        1.0 / (draft.theta ** (torch.arange(0, draft.head_dim, 2, dtype=torch.float32, device=device) / draft.head_dim))
    )
    record_numeric_tensor(inv)
    return inv


def rotate_half(values: torch.Tensor, positions: torch.Tensor, inverse: torch.Tensor) -> torch.Tensor:
    """Apply Qwen3 split-half rotary embeddings (FP32 angles, BF16 cos/sin)."""
    frequencies = positions.clamp_min(0).float()[:, None] * inverse[None]
    angles = torch.cat((frequencies, frequencies), dim=-1)
    cos = angles.cos().to(values.dtype)
    sin = angles.sin().to(values.dtype)
    left, right = values.chunk(2, dim=-1)
    return values * cos[:, None] + torch.cat((-right, left), dim=-1) * sin[:, None]


def context_slots(metadata, counts: torch.Tensor, *, page_tokens: int = PAGE_TOKENS) -> torch.Tensor:
    """Map accepted target token positions into physical paged draft KV slots."""
    offset = metadata.positions - metadata.starts[metadata.requests]
    count = counts[metadata.requests]
    live = (metadata.positions >= 0) & (offset >= 0) & (offset < count)
    columns = metadata.positions.clamp_min(0) // page_tokens
    rows = torch.arange(metadata.positions.numel(), device=metadata.positions.device)
    page = metadata.token_page_table[rows, columns.clamp(max=metadata.token_page_table.shape[1] - 1)]
    live = live & (page >= 0) & (columns < metadata.token_page_table.shape[1])
    slot = page.long() * page_tokens + metadata.positions.remainder(page_tokens)
    return torch.where(live, slot, -1)


def _make_kv_scale(value: float, device) -> torch.Tensor:
    tensor = persistent_copy(torch.tensor([float(value)], dtype=torch.float32, device=device))
    record_numeric_tensor(tensor)
    return tensor


def _cast_kv(
    values: torch.Tensor, target_dtype: torch.dtype, inv_scale: torch.Tensor | None = None
) -> torch.Tensor:
    """Cast BF16 draft K/V proposals to the draft KV cache dtype with optional FP8 E4M3 scaling."""
    if values.dtype == target_dtype:
        return values
    if target_dtype == torch.float8_e4m3fn:
        scaled = values.float() * inv_scale if inv_scale is not None else values
        return scaled.clamp(-448.0, 448.0).to(target_dtype)
    raise ValueError(f"unsupported DSpark KV cast {values.dtype} -> {target_dtype}")


def stage_paged_tail(
    history: torch.Tensor,
    values: torch.Tensor,
    metadata,
    tail_pages: int,
    *,
    inv_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Stage each request's committed partial page and active proposal rows into private tail pages."""
    m = metadata
    rows, page_tokens = m.starts.numel(), history.shape[1]
    offsets = torch.arange(tail_pages * page_tokens, device=values.device)[None]
    prefix = m.starts.remainder(page_tokens)[:, None]
    columns = (m.starts // page_tokens).clamp(max=m.page_table.shape[1] - 1)
    requests = torch.arange(rows, device=values.device)
    source_pages = m.page_table[requests, columns].long().clamp_min(0)
    previous = history[source_pages[:, None], offsets.remainder(page_tokens)]
    indices = (m.query_start_loc[:-1, None] + offsets - prefix).clamp(0, values.shape[0] - 1)
    current = _cast_kv(values[indices], history.dtype, inv_scale)
    valid = (m.lengths[:, None] > 0) & (offsets < prefix + m.lengths[:, None])
    zero = values.new_zeros((), dtype=history.dtype)
    return torch.where(
        valid[:, :, None, None],
        torch.where((offsets < prefix)[:, :, None, None], previous, current),
        zero,
    ).view(rows * tail_pages, page_tokens, *values.shape[1:])


def _norm(source: torch.Tensor, weight: torch.Tensor, output: torch.Tensor, *, eps: float, session, name: str):
    return PreparedRMSNorm(source, weight, output, eps=eps, session=session, name=name).functional()


class PreparedContext:
    """Project accepted target auxiliary features once into every draft layer's paged BF16 KV cache."""

    def __init__(
        self,
        weights,
        auxiliary: torch.Tensor,
        metadata,
        pool,
        *,
        session,
        name: str,
        workspace,
        runtime,
        coordinator,
        examples=None,
    ):
        del metadata, workspace
        config, draft = weights.config, weights.draft
        d = config.draft
        eps = d.eps
        tokens, device = auxiliary.shape[0], auxiliary.device
        _, kv_heads = d.local_heads(weights.shard)
        hidden = config.hidden
        examples = {} if examples is None else examples

        def example(role: str, *shape: int, dtype=torch.bfloat16) -> torch.Tensor:
            return declaration_tensor(examples, "ergo.dspark.context." + role, (tokens, *shape), dtype, device)

        projected = example("projected", hidden)
        normalized = example("normalized", hidden)
        kv = example("kv", 2 * d.layers * kv_heads * d.head_dim)
        key = example("key", kv_heads, d.head_dim)
        value = example("value", kv_heads, d.head_dim)
        slots = example("slots", dtype=torch.int64)

        self.gather = _prepare_context_gather(
            auxiliary, projected, runtime=runtime, coordinator=coordinator, session=session, name=name + ".gather"
        )
        self.hidden_norm = _norm(projected, draft.hidden_norm, normalized, eps=eps, session=session, name=name + ".hidden_norm")
        self.project_kv = UnquantizedProjection(
            normalized, draft.context_kv, kv, session=session, name=name + ".kv"
        ).functional(session=session)
        self.inverse = inverse_frequencies(d, device)
        self.head_dim = d.head_dim
        self.key_shape = (tokens, kv_heads, d.head_dim)
        self.stages = []
        fp8_kv = DRAFT_KV_DTYPE == torch.float8_e4m3fn
        unit_scale = _make_kv_scale(1.0, device) if fp8_kv else None
        for index, layer in enumerate(draft.layers):
            key_norm = _norm(
                key.flatten(0, 1),
                layer.key_norm,
                key.flatten(0, 1),
                eps=eps,
                session=session,
                name=f"{name}.{index}.k_norm",
            )
            raw_v_scale = draft.kv_v_scales[index] if index < len(draft.kv_v_scales) else 1.0
            v_scale = _make_kv_scale(raw_v_scale, device) if fp8_kv else None
            writer = PreparedPagedKVWriter(
                key,
                value,
                pool.draft_cache(index, "key"),
                pool.draft_cache(index, "value"),
                slots,
                k_scale=unit_scale,
                v_scale=v_scale,
                session=session,
                name=f"{name}.{index}.write",
                caller_owned_placeholders=True,
            ).functional()
            self.stages.append((key_norm, writer))

    def functional(self):
        return self

    def __call__(self, auxiliary: torch.Tensor, counts: torch.Tensor, metadata) -> None:
        projected = self.gather(auxiliary)
        normalized = self.hidden_norm(projected)
        kv = self.project_kv(normalized)
        slots = context_slots(metadata, counts, page_tokens=PAGE_TOKENS)
        chunks = kv.view(kv.shape[0], len(self.stages), 2, -1)
        for index, (key_norm, writer) in enumerate(self.stages):
            key = key_norm(chunks[:, index, 0].contiguous().view(-1, self.head_dim)).view(self.key_shape)
            key = rotate_half(key, metadata.positions, self.inverse)
            value = chunks[:, index, 1].contiguous().view(self.key_shape)
            writer(key, value, slots)

    def scratch_tensors(self):
        return ()


@dataclass(frozen=True)
class DraftScratch:
    local_embedding: torch.Tensor
    embedding: torch.Tensor
    hidden: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attended: torch.Tensor
    partial: torch.Tensor
    output: torch.Tensor
    mlp: MLPScratch
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(cls, config, shard, tokens: int, block: int, device) -> DraftScratch:
        del block
        d = config.draft
        heads, kv_heads = d.local_heads(shard)
        hidden = config.hidden
        local_hidden = hidden // shard.world_size
        local_inter = d.intermediate // shard.world_size
        local_vocab = config.vocabulary_partition(shard)[2]

        def empty(*shape: int, dtype=torch.bfloat16) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, device=device)

        return cls(
            local_embedding=empty(tokens, local_hidden, dtype=torch.float32),
            embedding=empty(tokens, hidden, dtype=torch.float32),
            hidden=empty(tokens, hidden),
            qkv=empty(tokens, (heads + 2 * kv_heads) * d.head_dim),
            query=empty(tokens, heads, d.head_dim),
            key=empty(tokens, kv_heads, d.head_dim),
            value=empty(tokens, kv_heads, d.head_dim),
            attended=empty(tokens, heads, d.head_dim),
            partial=empty(tokens, hidden),
            output=empty(tokens, hidden),
            mlp=MLPScratch.allocate(tokens, hidden, local_inter, device),
            local_logits=empty(tokens, local_vocab),
            logits=empty(tokens, config.vocabulary),
        )

    def rows(self, tokens: int, samples: int) -> DraftScratch:
        if samples != tokens:
            raise ValueError("Ergo DSpark projects every block position")
        return type(self)(
            *(
                self.mlp.rows(tokens) if name == "mlp" else getattr(self, name)[:tokens]
                for name in self.__dataclass_fields__
            )
        )


class DraftAttention:
    """Causal sliding-window Qwen3 GQA over paged FP8 draft context plus private proposal tail pages."""

    def __init__(
        self,
        index: int,
        weights,
        config,
        scratch: DraftScratch,
        metadata,
        pool,
        block: int,
        *,
        v_kv_scale: float = 1.0,
        runtime,
        coordinator,
        session,
        name: str,
        workspace,
    ):
        d = config.draft
        eps = d.eps
        self.query_shape = tuple(scratch.query.shape)
        self.key_shape = tuple(scratch.key.shape)
        self.head_dim = d.head_dim
        self.inverse = inverse_frequencies(d, scratch.hidden.device)
        self.qkv = UnquantizedProjection(
            scratch.hidden, weights.qkv, scratch.qkv, session=session, name=name + ".qkv"
        ).functional(session=session)
        self.q_norm = _norm(
            scratch.query.flatten(0, 1),
            weights.query_norm,
            scratch.query.flatten(0, 1),
            eps=eps,
            session=session,
            name=name + ".q_norm",
        )
        self.k_norm = _norm(
            scratch.key.flatten(0, 1),
            weights.key_norm,
            scratch.key.flatten(0, 1),
            eps=eps,
            session=session,
            name=name + ".k_norm",
        )
        self.key_cache = pool.draft_cache(index, "key")
        self.value_cache = pool.draft_cache(index, "value")
        rows = metadata.lengths.numel()
        self.tail_pages = (PAGE_TOKENS - 1 + block + PAGE_TOKENS - 1) // PAGE_TOKENS
        tail_shape = (rows * self.tail_pages, PAGE_TOKENS, *self.key_shape[1:])
        tail_key = torch.empty(tail_shape, dtype=DRAFT_KV_DTYPE, device=scratch.hidden.device)
        tail_value = torch.empty(tail_shape, dtype=DRAFT_KV_DTYPE, device=scratch.hidden.device)
        fp8_kv = DRAFT_KV_DTYPE == torch.float8_e4m3fn
        unit_scale = _make_kv_scale(1.0, scratch.hidden.device) if fp8_kv else None
        v_descale = _make_kv_scale(v_kv_scale, scratch.hidden.device) if fp8_kv else None
        self.v_inv_scale = _make_kv_scale(1.0 / v_kv_scale, scratch.hidden.device) if fp8_kv else None
        self.attention = PreparedPagedAttention(
            scratch.query,
            self.key_cache,
            self.value_cache,
            metadata.page_table,
            metadata.lengths,
            metadata.query_start_loc,
            scratch.attended,
            mode="verify",
            width=block,
            window=d.window - 1,
            causal=True,
            k_descale=unit_scale,
            v_descale=v_descale,
            tail_key=tail_key,
            tail_value=tail_value,
            tuning_page_count=int(pool.memory_capacity[1].item()),
            session=session,
            workspace=workspace,
            name=name + ".attention",
            caller_owned_placeholders=True,
        ).functional(
            session=session,
            k_cache=self.key_cache,
            v_cache=self.value_cache,
            page_table=None,
            cache_seqlens=None,
            cu_seqlens_q=None,
            tail_key=None,
            tail_value=None,
        )
        self.output = UnquantizedProjection(
            scratch.attended.flatten(1),
            weights.output,
            scratch.partial,
            session=session,
            name=name + ".output",
        ).functional(session=session)
        self.reduce = PreparedChunkedAllReduce(
            scratch.partial,
            scratch.output,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".reduce",
        ).functional(session=session)

    def __call__(self, hidden: torch.Tensor, metadata) -> torch.Tensor:
        m = metadata
        q_width = self.query_shape[1] * self.query_shape[2]
        kv_width = self.key_shape[1] * self.key_shape[2]
        q, k, v = self.qkv(hidden).split((q_width, kv_width, kv_width), dim=-1)
        q = self.q_norm(q.contiguous().view(-1, self.head_dim)).view(self.query_shape)
        k = self.k_norm(k.contiguous().view(-1, self.head_dim)).view(self.key_shape)
        q = rotate_half(q, m.positions, self.inverse)
        k = rotate_half(k, m.positions, self.inverse)
        v = v.contiguous().view(self.key_shape)
        tail_key = stage_paged_tail(self.key_cache, k, m, self.tail_pages)
        tail_value = stage_paged_tail(self.value_cache, v, m, self.tail_pages, inv_scale=self.v_inv_scale)
        lengths = torch.where(m.lengths > 0, m.starts.int() + m.lengths, 0)
        attended = self.attention(
            q,
            page_table=m.page_table,
            cache_seqlens=lengths,
            cu_seqlens_q=m.query_start_loc,
            tail_key=tail_key,
            tail_value=tail_value,
        )
        return self.reduce(self.output(attended.flatten(1)))


class DraftLayer:
    def __init__(
        self,
        index: int,
        weights,
        config,
        scratch: DraftScratch,
        metadata,
        pool,
        block: int,
        *,
        v_kv_scale: float = 1.0,
        runtime,
        coordinator,
        session,
        name: str,
        workspace,
    ):
        eps = config.draft.eps
        self.input_norm = _norm(
            scratch.hidden, weights.input_norm, scratch.hidden, eps=eps, session=session, name=name + ".input_norm"
        )
        self.attention = DraftAttention(
            index,
            weights,
            config,
            scratch,
            metadata,
            pool,
            block,
            v_kv_scale=v_kv_scale,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".attention",
            workspace=workspace,
        )
        self.post_norm = _norm(
            scratch.hidden,
            weights.post_attention_norm,
            scratch.hidden,
            eps=eps,
            session=session,
            name=name + ".post_norm",
        )
        s = scratch.mlp
        self.mlp = PreparedMLP(
            scratch.hidden,
            weights.mlp,
            s.gate_up,
            s.intermediate,
            s.output,
            session=session,
            workspace=workspace,
            name=name + ".mlp",
            activation_mode="a16",
        ).functional(session=session)
        self.mlp_reduce = PreparedChunkedAllReduce(
            s.output,
            scratch.output,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".mlp.reduce",
        ).functional(session=session)

    def __call__(self, hidden: torch.Tensor, metadata) -> torch.Tensor:
        hidden = hidden + self.attention(self.input_norm(hidden), metadata)
        return hidden + self.mlp_reduce(self.mlp(self.post_norm(hidden)))


class PreparedDraft:
    """Run five causal sliding-window Qwen3 draft layers sharing Ergo's embedding and vocabulary head."""

    def __init__(
        self,
        weights,
        scratch: DraftScratch,
        metadata,
        pool,
        *,
        block: int,
        runtime,
        vocabulary_runtime,
        embedding_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        draft_vocabulary_runtime=None,
        vocabulary_parallel: bool = False,
        **kwargs,
    ):
        del kwargs
        config, draft = weights.config, weights.draft
        eps = config.draft.eps
        self.batch = metadata.lengths.numel()
        self.hidden_size = config.hidden
        self.head_hidden_shape = (self.batch, block, config.hidden)
        self.local_logit_shape = tuple(scratch.local_logits.shape)
        self.local_logit_dtype = scratch.local_logits.dtype
        self.logit_shape = self.local_logit_shape if vocabulary_parallel else tuple(scratch.logits.shape)
        self.logit_dtype = self.local_logit_dtype if vocabulary_parallel else scratch.logits.dtype

        self.embedding = PreparedShardedEmbedding(
            weights.embedding,
            metadata.token_ids,
            scratch.local_embedding,
            scratch.embedding,
            runtime=embedding_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".embedding",
            num_rows=metadata.live_counts[:1],
        ).functional(session=session, dynamic_inputs=True)
        self.layers = [
            DraftLayer(
                index,
                layer_weights,
                config,
                scratch,
                metadata,
                pool,
                block,
                v_kv_scale=draft.kv_v_scales[index] if index < len(draft.kv_v_scales) else 1.0,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.layer{index}",
                workspace=workspace,
            )
            for index, layer_weights in enumerate(draft.layers)
        ]
        self.norm = _norm(
            scratch.hidden, draft.norm, scratch.hidden, eps=eps, session=session, name=name + ".norm"
        )
        head_weight = weights.head if draft.draft_head is None else draft.draft_head
        gather_runtime = vocabulary_runtime if draft_vocabulary_runtime is None else draft_vocabulary_runtime
        self.head = PreparedVocabularyProjection(
            scratch.hidden,
            head_weight,
            scratch.local_logits,
            scratch.local_logits if vocabulary_parallel else scratch.logits,
            runtime=gather_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".head",
            workspace=workspace,
            gather=not vocabulary_parallel,
        ).functional(session=session)

    def release_outputs(self):
        return self

    def __call__(self, metadata):
        hidden = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1]).to(torch.bfloat16)
        for layer in self.layers:
            hidden = layer(hidden, metadata)
        head_hidden = self.norm(hidden[metadata.sample_indices].contiguous())
        logits = self.head(head_hidden)
        return logits, None, {"head_hidden": head_hidden.view(self.batch, -1, self.hidden_size)}


class PreparedMarkov:
    """Compute replicated FP32 Markov transition logits for non-fused proposal batches."""

    def __init__(self, weights, tokens: torch.Tensor, *, runtime, coordinator, session, name: str, examples=None):
        del runtime, coordinator
        rows, device = tokens.numel(), tokens.device
        draft = weights.draft
        vocabulary = weights.config.vocabulary
        examples = {} if examples is None else examples
        embedding = declaration_tensor(
            examples, "ergo.dspark.markov.embedding", (rows, weights.config.draft.markov_rank), torch.bfloat16, device
        )
        logits = declaration_tensor(
            examples, "ergo.dspark.markov.logits", (rows, vocabulary), torch.float32, device
        )
        self.embed = PreparedEmbedding(
            draft.markov_embedding, tokens, embedding, session=session, name=name + ".embed"
        ).functional(session=session, dynamic_inputs=True)
        self.projection = UnquantizedProjection(
            embedding, draft.markov_head, logits, session=session, name=name + ".head"
        ).functional(session=session)

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.projection(self.embed(token_ids=tokens))


@dataclass(frozen=True)
class DraftForwards:
    decoder: object
    context: object
    draft: object
    markov: object = None


def _speculative_decoder(
    weights,
    _tables,
    scratch,
    metadata,
    pool,
    *,
    mode: str,
    vocabulary_parallel: bool = False,
    compact_logits: bool = False,
    **kwargs,
):
    from .decoder import PreparedDecoder

    return PreparedDecoder(
        weights,
        scratch,
        metadata,
        pool,
        mode=mode,
        vocabulary_parallel=vocabulary_parallel,
        compact_logits=compact_logits,
        **kwargs,
    )


class SpeculativePreparation:
    """Shared Ergo DSpark preparation state consumed by PreparedParallelDraftRound."""

    def __init__(
        self,
        weights,
        pool,
        requests,
        inputs,
        scratch,
        *,
        completion,
        frame,
        sequence,
        session,
        workspace,
        collectives: dict,
        draft_tokens: int,
        context_runtime,
        draft_vocabulary_runtime=None,
        page_tokens: int = PAGE_TOKENS,
        examples=None,
    ):
        d = weights.config.draft
        if not 0 <= draft_tokens <= d.block_size:
            raise ValueError(f"Ergo DSpark permits 0..{d.block_size} proposals per block, got {draft_tokens}")
        self.weights = weights
        self.tables = None
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.scratch = scratch
        self.page_tokens = page_tokens
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.session = session
        self.workspace = workspace
        self.collectives = dict(collectives)
        # Use full-vocabulary verification with fused replicated Markov proposals so Ergo's
        # published top_p=0.99 default, top_k, min_p, greedy, and grammar masks all remain active.
        self.vocabulary_parallel_sampling = False
        self.markov_runtime = None
        self.block_proposal_broadcast = True
        # Anchor token at position 0 predicts the first draft token directly (sample_from_anchor=True).
        self.block_size = max(1, draft_tokens)
        self.logit_offset = 0
        coordinator = collectives["coordinator"]
        self.forwards = DraftForwards(
            decoder=_speculative_decoder,
            context=partial(PreparedContext, runtime=context_runtime, coordinator=coordinator, examples=examples),
            draft=partial(
                PreparedDraft,
                block=self.block_size,
                draft_vocabulary_runtime=draft_vocabulary_runtime,
            ),
            markov=partial(PreparedMarkov, examples=examples),
        )
        self.rng = SpeculativeRngState.allocate(pool.backing.device, capacity=requests.capacity)
        self.generation, self.offset = (
            persistent_zeros(requests.generation.shape, requests.generation.dtype, requests.generation.device)
            for _ in range(2)
        )
        self.draft_scratch = DraftScratch.allocate(
            weights.config,
            weights.shard,
            requests.capacity * self.block_size,
            self.block_size,
            pool.backing.device,
        )

    def release_examples(self):
        self.scratch = self.draft_scratch = None
